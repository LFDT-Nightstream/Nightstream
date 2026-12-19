import ProtogaLattice.Proofs.Folding.Lane.Bind

/-! # Fixed-candidate bad sets for the three ring challenges before extraction

Akita, ePrint 2026/1983, Definition 10.16(vii). -/

namespace ProtogaLattice.Protocols.FoldSegment
open Math Relations RoK Finset
open scoped Classical

variable {R : Type*} [CommRing R] {n : ℕ} (v a : Fin n → R) (t : ℕ)

def exactRows := ∀ i, v i = 0 ∧ a i = 0

def atSigma (σ : R) :=
  (∑ i : Fin n, pow (sigmaVec t σ) i * v i = 0) ∧ (∑ i : Fin n, pow (sigmaVec t σ) i * a i = 0)

def atAlpha {t : ℕ} (σ δ : R) (F : Fin t → R) (α : R) :=
  (∑ i : Fin n, pow (fun l => sigmaVec t σ l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) ∧
    ∑ i : Fin n, pow (fun l => sigmaVec t σ l + α * δ ^ 2 ^ (l : ℕ)) i * a i =
      0 + ∑ j, F j * α ^ ((j : ℕ) + 1)

variable (C : Finset R) (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R)

noncomputable def sigmaBad := C.filter fun σ => ¬ exactRows v a ∧ atSigma v a t σ

noncomputable def alphaBad (σ δ : R) (F : Fin t → R) :=
  C.filter fun α => ¬ atSigma v a t σ ∧ atAlpha v a σ δ F α

include hC in
theorem sigma_bound (hn : n ≤ 2^t) : (sigmaBad v a t C).card ≤ n-1 := by
  by_cases ok : exactRows v a
  · simp [sigmaBad,ok]
  unfold exactRows at ok
  push Not at ok
  obtain ⟨i,hi⟩ := ok
  by_cases zero : v i = 0
  · refine le_trans (card_le_card ?_) (card_sigma_bad_le hC hn (hi zero))
    exact fun σ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.2⟩
  · refine le_trans (card_le_card ?_) (card_sigma_bad_le hC hn zero)
    exact fun σ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.1⟩

include hC in
theorem alpha_bound (σ δ : R) (F : Fin t → R) : (alphaBad v a t C σ δ F).card ≤ t := by
  by_cases ok : atSigma v a t σ
  · simp [alphaBad,ok]
  by_cases zero : ∑ i : Fin n, pow (sigmaVec t σ) i * v i = 0
  · have ne : ∑ i : Fin n, pow (sigmaVec t σ) i * a i ≠ 0 := fun z => ok ⟨zero,z⟩
    refine le_trans (card_le_card ?_) (card_seed_acc_le hC _ _ ne δ F)
    exact fun α h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.2⟩
  · refine le_trans (card_le_card ?_) (card_seed_acc_le hC _ _ zero δ (fun _ => 0))
    intro α h
    exact mem_filter.mpr ⟨(mem_filter.mp h).1,by simpa using (mem_filter.mp h).2.2.1⟩

theorem persist_sigma {σ : R} (mem : σ ∈ C) (outside : σ ∉ sigmaBad v a t C)
    (bad : ¬ exactRows v a) : ¬ atSigma v a t σ :=
  fun ok => outside (mem_filter.mpr ⟨mem,bad,ok⟩)

theorem persist_alpha (σ δ : R) (F : Fin t → R) {α : R} (mem : α ∈ C)
    (outside : α ∉ alphaBad v a t C σ δ F) (bad : ¬ atSigma v a t σ) :
    ¬ atAlpha v a σ δ F α :=
  fun ok => outside (mem_filter.mpr ⟨mem,bad,ok⟩)

end ProtogaLattice.Protocols.FoldSegment
