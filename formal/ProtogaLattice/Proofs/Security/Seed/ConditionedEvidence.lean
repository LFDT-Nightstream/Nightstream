import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Constant

/-!
# Seed-conditional success of one evidence machine
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeedConditionedEvidence

open Protocols.IVC OutputSupport

open Classical in
/-- Success over the private tape of one fixed evidence machine at the specified seed. -/
noncomputable def conditional {bits : ℕ → ℕ}
    (A : Run bits) (wins : List UInt8 → List Bool → Prop) (z : Seed) : ℚ :=
  let seed := List.ofFn z
  let x := seedBits seed
  ((Finset.univ.filter fun r => wins seed (A x r)).card : ℚ) / (2 ^ bits x.length)

open Classical in
/-- The fraction of seeds where this machine's conditional success reaches the threshold. -/
noncomputable def seedFraction {bits : ℕ → ℕ}
    (A : Run bits) (wins : List UInt8 → List Bool → Prop) (τ : ℚ) : ℚ :=
  ((Finset.univ.filter fun z => τ ≤ conditional A wins z).card : ℚ) / Fintype.card Seed

theorem average {bits : ℕ → ℕ} (A : Run bits) (wins : List UInt8 → List Bool → Prop) :
    evidenceChance 32 A wins = (∑ z : Seed, conditional A wins z) / Fintype.card Seed := rfl

theorem conditional_nonneg {bits : ℕ → ℕ} (A : Run bits) (wins : List UInt8 → List Bool → Prop)
    (z : Seed) : 0 ≤ conditional A wins z := by
  unfold conditional
  positivity

attribute [local irreducible] conditional

theorem sum_le_budget {bits : ℕ → ℕ} (A : Run bits) (wins : List UInt8 → List Bool → Prop)
    (δ : ℚ) (bound : evidenceChance 32 A wins ≤ δ) :
    (∑ z : Seed, conditional A wins z) ≤ δ * Fintype.card Seed := by
  rw [average] at bound
  have card_pos : 0 < (Fintype.card Seed : ℚ) := by
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card Seed)
  exact (div_le_iff₀ card_pos).mp bound

set_option maxRecDepth 5000 in
open Classical in
theorem seedFraction_le {bits : ℕ → ℕ} (A : Run bits) (wins : List UInt8 → List Bool → Prop)
    (δ τ : ℚ) (bound : evidenceChance 32 A wins ≤ δ) (positive : 0 < τ) :
    seedFraction A wins τ ≤ δ / τ := by
  let large := Finset.univ.filter fun z => τ ≤ conditional A wins z
  have card_pos : 0 < (Fintype.card Seed : ℚ) := by
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card Seed)
  have sum_lower : (large.card : ℚ) * τ ≤ ∑ z : Seed, conditional A wins z := calc
    _ = ∑ _z ∈ large, τ := by simp only [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ z ∈ large, conditional A wins z := by
      apply Finset.sum_le_sum
      intro z hz
      exact (Finset.mem_filter.mp hz).2
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun z _ _ =>
      conditional_nonneg A wins z
  change (large.card : ℚ) / Fintype.card Seed ≤ δ / τ
  exact (div_le_div_iff₀ card_pos positive).mpr (sum_lower.trans (sum_le_budget A wins δ bound))

set_option maxRecDepth 5000 in
theorem conditional_le {bits : ℕ → ℕ} (A : Run bits) (wins : List UInt8 → List Bool → Prop)
    (δ : ℚ) (bound : evidenceChance 32 A wins ≤ δ) (z : Seed) :
    conditional A wins z ≤ (2 : ℚ)^256 * δ := calc
  _ ≤ ∑ y : Seed, conditional A wins y :=
    Finset.single_le_sum (fun y _ => conditional_nonneg A wins y) (Finset.mem_univ z)
  _ ≤ δ * Fintype.card Seed := sum_le_budget A wins δ bound
  _ = _ := by rw [SeededKernelCoverage.seedCount, Nat.cast_pow, Nat.cast_ofNat, mul_comm]

/-- For each preselected setup seed there is an admitted constant reporter with unit success at
that seed. The reporter may depend on the seed. -/
theorem constant_for_seed (base : Wire) (app : Encoding Application) (a : Application) (z : Seed) :
    ∃ A : Run (fun _ => 0),
      (ConstantOutput.profile (SeededKernelConstant.width app a)).Admits (fun _ => 0) A ∧
      conditional A (solutionWins (FramedMSIS.wire base app)) z = 1 := by
  classical
  obtain ⟨v,valid⟩ := SeededKernelCoverage.exists_for_seed z
  have wins := (SeededKernelConstant.wins_iff base app a (List.ofFn z) v).mpr valid
  refine ⟨fun _ _ => SeededKernelConstant.output app a v, SeededKernelConstant.admitted app a v, ?_⟩
  simp only [conditional, wins, Finset.filter_const, ite_true, Finset.card_univ, Fintype.card_unique,
    Nat.cast_one, pow_zero, div_one]

theorem budgeted_bounds (event : List UInt8 → List Bool → Prop) (p : MachineProfile)
    (δ τ : ℚ) (hard : BoundedSuccess event p δ) (positive : 0 < τ)
    (bits : ℕ → ℕ) (A : Run bits) (admitted : p.Admits bits A) :
    seedFraction A event τ ≤ δ / τ ∧
      ∀ z : OutputSupport.Seed, conditional A event z ≤ (2 : ℚ)^256 * δ :=
  ⟨seedFraction_le A event δ τ (hard bits A admitted) positive,
    conditional_le A event δ (hard bits A admitted)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeedConditionedEvidence
