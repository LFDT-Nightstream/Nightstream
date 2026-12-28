import tests.Whiteout.AdaptiveFork
import tests.Whiteout.ForkCubic

/-! # Charging two reruns to the distinct addresses queried -/

namespace Whiteout.Forking
open ProtogaLattice.Compression.Game ProtogaLattice.RoK Finset Function
open scoped BigOperators Classical
noncomputable section

variable {A K L Out : Type} [DecidableEq K] [Fintype K] [Fintype A] [Nonempty A]
  (run : (K → A) → K → Option L) {μ τ : ℝ}

def pairAt (k : K) (ω : K → A) (y z : A) :=
  triple (run ω k) (sectionAt run ω k y) (sectionAt run ω k z)

theorem pair_charge (t : OracleComp K A Out) (k : K) (pos : 0 ≤ μ) (ht : 0 ≤ τ)
    (touch : ∀ ω, run ω k ≠ none → k ∈ visited t ω)
    (light : ∀ ω, Light (sectionAt run ω k) μ) :
    3 * τ^2 * chance (fun ω => run ω k ≠ none) ≤
      (𝔼 ω, 𝔼 y, 𝔼 z, flag (pairAt run k ω y z)) +
      (𝔼 ω, flag (k ∈ visited t ω) * penalty μ τ) := by
  rw [chance,mul_expect,← expect_add_distrib,resample k,resample k
    (fun ω => (𝔼 y, 𝔼 z, flag (pairAt run k ω y z)) + flag (k ∈ visited t ω) * penalty μ τ)]
  apply expect_le_expect
  intro ω _
  rw [expect_add_distrib,← mul_expect]
  have eqn (x : A) : flag (k ∈ visited t (update ω k x)) = flag (k ∈ visited t ω) :=
    congrArg flag (propext (stable t ω k x))
  simp_rw [eqn]
  rw [Fintype.expect_const]
  by_cases reached : k ∈ visited t ω
  · simp only [show flag (k ∈ visited t ω) = 1 by simp [flag,reached],one_mul]
    have same (x y z : A) : pairAt run k (update ω k x) y z =
        triple (sectionAt run ω k x) (sectionAt run ω k y) (sectionAt run ω k z) := by
      simp only [pairAt,sectionAt,update_idem]
    simp_rw [same]
    exact three_mass _ (light ω) pos ht
  · have absent (x : A) : ¬run (update ω k x) k ≠ none :=
      fun h => reached ((stable t ω k x).mp (touch _ h))
    simp only [absent,ite_false,Fintype.expect_const,mul_zero]
    simp only [show flag (k ∈ visited t ω) = 0 by simp [flag,reached],zero_mul,add_zero]
    apply expect_nonneg; intro _ _
    apply expect_nonneg; intro _ _
    exact expect_nonneg fun _ _ => flag_nonneg _

def pairSuccess (pick : (K → A) → K) (p : (K → A) × A × A) :=
  pairAt run (pick p.1) p.1 p.2.1 p.2.2

theorem two_draws (t : OracleComp K A Out) (pick : (K → A) → K)
    (unique : ∀ ω k, run ω k ≠ none → k = pick ω)
    {q : ℕ} (pos : 0 ≤ μ) (ht : 0 ≤ τ)
    (limit : ∀ ω, (visited t ω).card ≤ q)
    (touch : ∀ ω k, run ω k ≠ none → k ∈ visited t ω)
    (light : ∀ ω k, Light (sectionAt run ω k) μ) :
    3 * τ^2 * chance (fun ω => run ω (pick ω) ≠ none) ≤
      chance (pairSuccess run pick) + q * penalty μ τ := by
  have cost := sum_le_sum (s := univ) fun k _ =>
    pair_charge run t k pos ht (fun ω => touch ω k) (fun ω => light ω k)
  rw [← mul_sum,sum_add_distrib] at cost
  have total : (∑ k, chance (fun ω => run ω k ≠ none)) =
      chance (fun ω => run ω (pick ω) ≠ none) := by
    change (∑ k, 𝔼 ω, flag (run ω k ≠ none)) = 𝔼 ω, flag (run ω (pick ω) ≠ none)
    rw [← mean_sum]
    apply expect_congr rfl
    intro ω _
    apply sum_eq_single_of_mem (pick ω) (mem_univ _)
    intro k _ ne
    exact ite_eq_right fun h => ne (unique ω k h)
  rw [total] at cost
  apply cost.trans
  apply add_le_add
  · rw [← mean_sum,chance,← univ_product_univ,expect_product]
    apply expect_le_expect
    intro ω _
    rw [← mean_sum,← univ_product_univ,expect_product]
    apply expect_le_expect
    intro y _
    rw [← mean_sum]
    apply expect_le_expect
    intro z _
    change (∑ k, flag (pairAt run k ω y z)) ≤ flag (pairAt run (pick ω) ω y z)
    apply le_of_eq
    apply sum_eq_single_of_mem (pick ω) (mem_univ _)
    intro k _ ne
    exact ite_eq_right fun h => ne (unique ω k h.1)
  · rw [← mean_sum]
    apply expect_le univ_nonempty
    intro ω _
    rw [← sum_mul]
    apply mul_le_mul_of_nonneg_right _ (by unfold penalty; positivity)
    have eq (j : K) : flag (j ∈ visited t ω) = if j ∈ visited t ω then 1 else 0 := by
      by_cases e : j ∈ visited t ω <;> simp [flag,e]
    simp_rw [eq]
    rw [sum_boole,show univ.filter (· ∈ visited t ω) = visited t ω by ext; simp]
    exact_mod_cast limit ω

end
end Whiteout.Forking
