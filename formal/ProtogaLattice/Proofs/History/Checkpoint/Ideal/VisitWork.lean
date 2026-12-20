import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnMean

/-! # Expected work on visits that can be selected -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)
  (price : K → Ω → ℝ)

noncomputable def supported (i : Ω) := (visits i).filter fun k => ∃ j, pick j = some k

theorem supported_mem (i : Ω) (k : K) :
    k ∈ supported visits pick i ↔ k ∈ visits i ∧ ∃ j, pick j = some k := mem_filter

noncomputable def visitWork (n : ℕ) (k : K) (_ : Ω) :=
  (𝔼 j : pool visits k, price k j.val) * Retry.calls (Retry.rejects (returns visits pick k)) n

local notation "work" => visitWork visits pick price

theorem work_zero (k : K) (i : Ω) : work 0 k i = 0 := by
  rw [visitWork,Retry.calls,mul_zero]

theorem work_nonneg (pos : ∀ k i, 0 ≤ price k i) (n : ℕ) (k : K) (i : Ω) :
    0 ≤ work n k i :=
  mul_nonneg (expect_nonneg fun _ _ => pos ..)
    (Retry.calls_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) _)

theorem work_step (n : ℕ) (k : K) (i : Ω) :
    work (n+1) k i =
      𝔼 j : pool visits k, (price k j.val + if pick j.val = some k then 0 else work n k i) := by
  have eq (j : pool visits k) : (if pick j.val = some k then 0 else work n k i) =
      (if returns visits pick k j then (0:ℝ) else 1) * work n k i := by
    by_cases h : pick j.val = some k <;> simp [returns,reached,h]
  simp_rw [eq]
  rw [expect_add_distrib,← Finset.expect_mul]
  unfold visitWork Retry.rejects
  rw [Retry.calls]
  ring

theorem work_mean (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (pos : ∀ k i, 0 ≤ price k i) (n : ℕ) :
    (𝔼 i, atReturn pick (work n) i) ≤ 𝔼 i, ∑ k ∈ supported visits pick i, price k i := by
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card]
  apply div_le_div_of_nonneg_right _ (by positivity)
  simp_rw [at_sum visits pick cover,supported,sum_filter]
  rw [visit_sum visits (fun k i => if reached pick i k then work n k i else 0),
    visit_sum visits (fun k i => if ∃ j, pick j = some k then price k i else 0)]
  refine sum_le_sum fun k hk => ?_
  by_cases h : ∃ j, pick j = some k
  · simp only [h,ite_true]
    obtain ⟨i,_,mem⟩ := mem_biUnion.mp hk
    let : Nonempty ↥(pool visits k) := ⟨⟨i,mem_filter.mpr ⟨mem_univ _,mem⟩⟩⟩
    apply pool_sum
    let test := returns visits pick k
    let r := Retry.rejects test
    let c := 𝔼 j : pool visits k, price k j.val
    have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
    change (𝔼 j, if test j then c * Retry.calls r n else 0) ≤ c
    rw [weighted_const,show (1-r)*(c * Retry.calls r n) = c*(Retry.calls r n * (1-r)) by ring,
      Retry.calls_times_success]
    exact mul_le_of_le_one_right (expect_nonneg fun _ _ => pos ..) (sub_le_self _ (pow_nonneg lo n))
  · push Not at h
    simp [reached,h]

theorem support_bound (front back : Ω → ℝ) (i : Ω) (J : ℕ)
    (width : (supported visits pick i).card ≤ J)
    (start : 0 ≤ front i) (finish : 0 ≤ back i)
    (cap : ∀ k, price k i ≤ front i + if pick i = some k then back i else 0) :
    ∑ k ∈ supported visits pick i, price k i ≤ J * front i + back i := by
  refine (sum_le_sum fun k _ => cap k).trans ?_
  rw [sum_add_distrib,sum_const,nsmul_eq_mul]
  refine add_le_add (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr width) start) ?_
  cases pick i with
  | none => simp [finish]
  | some k =>
    simp only [Option.some.injEq,Finset.sum_ite_eq]
    split
    · exact le_rfl
    · exact finish

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
