import tests.Whiteout.ForkCounting
import tests.Whiteout.OracleTree

/-! # Replay failure bounds at adaptively selected oracle addresses -/

namespace Whiteout.Forking

open ProtogaLattice.RoK Finset Function ProtogaLattice.Compression.Game
open scoped Classical BigOperators
noncomputable section

variable {K A L Out : Type} [DecidableEq K] [DecidableEq L]

def answers (ω : K → A) (k : K) {n : ℕ} (xs : Fin n → A) : Fin (n+1) → A :=
  Fin.cons (ω k) xs

def sectionAt (run : (K → A) → K → Option L) (ω : K → A) (k : K) (a : A) :=
  run (update ω k a) k

def Labels (run : (K → A) → K → Option L) (ω : K → A) (k : K) {n : ℕ}
    (xs : Fin n → A) :=
  seen (sectionAt run ω k) (answers ω k xs) univ

def FailedAt (run : (K → A) → K → Option L) (k : K) {n : ℕ} (p : (K → A) × (Fin n → A)) :=
  run p.1 k ≠ none ∧ (Labels run p.1 k p.2).card ≤ 2

def loss (n : ℕ) (μ : ℝ) := 2 / ((n : ℝ) + 1) + 2 * μ

variable {μ : ℝ} (run : (K → A) → K → Option L)

omit [DecidableEq K] in
theorem answers_zero (ω : K → A) (k : K) {n : ℕ} (xs : Fin n → A) :
    answers ω k xs 0 = ω k := rfl

theorem failed_update (k : K) (ω : K → A) {n : ℕ} (xs : Fin n → A) (a : A) :
    FailedAt run k (update ω k a,xs) ↔
      Miss (sectionAt run ω k) (Fin.cons a xs : Fin (n+1) → A) 0 := by
  have same : sectionAt run (update ω k a) k = sectionAt run ω k := by
    funext b
    simp only [sectionAt,update_idem]
  simp only [FailedAt,Miss,Labels,answers,same,update_self,Fin.cons_zero]
  rfl

variable [Fintype A] [Nonempty A]

theorem at_address (n : ℕ) (k : K) (ω : K → A) (pos : 0 ≤ μ)
    (light : Light (sectionAt run ω k) μ) :
    (𝔼 a, 𝔼 xs : Fin n → A, flag (FailedAt run k (update ω k a,xs))) ≤ loss n μ := by
  have h := miss_bound _ light pos (0 : Fin (n+1))
  rw [Fintype.card_fin,Nat.cast_add,Nat.cast_one] at h
  apply le_trans _ h
  have e := Fintype.expect_equiv (Fin.consEquiv (fun _ : Fin (n+1) => A))
    (fun p => flag (FailedAt run k (update ω k p.1,p.2)))
    (fun v => flag (Miss (sectionAt run ω k) v 0))
    (fun p => congrArg flag (propext (failed_update run k ω p.2 p.1)))
  rw [← univ_product_univ,expect_product] at e
  exact e.le

variable [Fintype K]

theorem address_charge (t : OracleComp K A Out) (n : ℕ) (k : K) (pos : 0 ≤ μ)
    (touch : ∀ ω, run ω k ≠ none → k ∈ visited t ω)
    (light : ∀ ω, Light (sectionAt run ω k) μ) :
    (𝔼 p : (K → A) × (Fin n → A), flag (FailedAt run k p)) ≤
      𝔼 ω, flag (k ∈ visited t ω) * loss n μ := by
  rw [← univ_product_univ,expect_product,resample k]
  apply expect_le_expect
  intro ω _
  by_cases reached : k ∈ visited t ω
  · rw [flag,ite_eq_left reached,one_mul]
    exact at_address run n k ω pos (light ω)
  · rw [flag,ite_eq_right reached,zero_mul]
    apply expect_le univ_nonempty
    intro a _
    apply expect_le univ_nonempty
    intro xs _
    have no : ¬FailedAt run k (update ω k a, xs) :=
      fun h => reached ((stable t ω k a).mp (touch _ h.1))
    simp [flag,no]

theorem adaptive_bound (t : OracleComp K A Out) {q : ℕ} (n : ℕ) (pos : 0 ≤ μ)
    (limit : ∀ ω, (visited t ω).card ≤ q)
    (touch : ∀ ω k, run ω k ≠ none → k ∈ visited t ω)
    (light : ∀ ω k, Light (sectionAt run ω k) μ) :
    chance (fun p : (K → A) × (Fin n → A) => ∃ k, FailedAt run k p) ≤ q * loss n μ := by
  change (𝔼 p : (K → A) × (Fin n → A), flag (∃ k, FailedAt run k p)) ≤ _
  calc
    _ ≤ 𝔼 p : (K → A) × (Fin n → A), ∑ k, flag (FailedAt run k p) := by
      apply expect_le_expect
      intro p _
      by_cases hit : ∃ k, FailedAt run k p
      · obtain ⟨k,hk⟩ := hit
        have h := single_le_sum (f := fun j => flag (FailedAt run j p))
          (fun _ _ => flag_nonneg _) (mem_univ k)
        rw [flag,ite_eq_left (show ∃ k, FailedAt run k p from ⟨k,hk⟩)]
        simpa [flag,hk] using h
      · rw [flag,ite_eq_right hit]
        exact sum_nonneg (fun _ _ => flag_nonneg _)
    _ ≤ ∑ k, 𝔼 ω, flag (k ∈ visited t ω) * loss n μ := by
      rw [mean_sum]
      exact sum_le_sum fun k _ => address_charge run t n k pos
        (fun ω => touch ω k) (fun ω => light ω k)
    _ ≤ _ := by
      rw [← mean_sum]
      apply expect_le univ_nonempty
      intro ω _
      rw [← sum_mul]
      apply mul_le_mul_of_nonneg_right _ (by unfold loss; positivity)
      have count : (∑ i, flag (i ∈ visited t ω)) = ((univ.filter (· ∈ visited t ω)).card : ℝ) :=
        by
          have eq (j : K) : flag (j ∈ visited t ω) = if j ∈ visited t ω then 1 else 0 := by
            by_cases e : j ∈ visited t ω <;> simp [flag,e]
          simp_rw [eq]
          exact sum_boole _ _
      rw [count,show univ.filter (· ∈ visited t ω) = visited t ω by ext; simp]
      exact_mod_cast limit ω

end
end Whiteout.Forking
