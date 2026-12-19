import W22Selection

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} [Fintype Tape]

def chance (a : Event R bytes Tape) : ℝ :=
  𝔼 r : Seed, 𝔼 s : Supply, 𝔼 z : Tape,
    𝔼 b : Bank R r bytes, if a r s z b then (1 : ℝ) else 0

theorem mono {a b : Event R bytes Tape} (h : ∀ r s z t, a r s z t → b r s z t) :
    chance R a ≤ chance R b := by
  refine Finset.expect_le_expect fun r _ => Finset.expect_le_expect fun s _ =>
    Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun t _ => ?_
  split
  · rename_i hit
    rw [ite_eq_left (h r s z t hit)]
  · split <;> norm_num

theorem union (a b : Event R bytes Tape) :
    chance R (fun r s z t => a r s z t ∨ b r s z t) ≤ chance R a + chance R b := by
  unfold chance
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun r _ => Finset.expect_le_expect fun s _ =>
    Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun t _ => ?_
  by_cases ha : a r s z t <;> by_cases hb : b r s z t <;> norm_num [ha, hb]

variable {I : Type} [Fintype I]

theorem union_fin (a : I → Event R bytes Tape) :
    chance R (fun r s z t => ∃ i, a i r s z t) ≤ ∑ i, chance R (a i) := by
  unfold chance
  simp only [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun r _ => Finset.expect_le_expect fun s _ =>
    Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun t _ => ?_
  refine le_trans (le_of_eq ?_) (K30.Families.indicator_le (fun i => a i r s z t))
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

theorem any_le (a : I → Event R bytes Tape) {bound : ℝ} (h : ∀ i, chance R (a i) ≤ bound) :
    chance R (fun r s z t => ∃ i, a i r s z t) ≤ Fintype.card I * bound := by
  refine (union_fin R a).trans ((Finset.sum_le_sum fun i _ => h i).trans ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

variable (p : Family R bytes Tape) (pad : Padding R bytes)

abbrev Metric (r : Seed) := ∀ i, Arm R r bytes i → Coins R r bytes i → ℝ

def selectedCost (m : ∀ r, Supply → Metric R (bytes := bytes) r)
    (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes) : ℝ :=
  let i := chosen R p r s z b
  m r s i (arm R p pad r b i s z) (b i)

omit [Fintype Tape] in
theorem cost_le (budget : Budget R p) (m : ∀ r, Supply → Metric R (bytes := bytes) r)
    (positive : ∀ r s i a t, 0 ≤ m r s i a t)
    {limit : ℝ} (bounded : ∀ r s i a, a.QueryBound queries → (𝔼 t, m r s i a t) ≤ limit)
    (r : Seed) (s : Supply) (z : Tape) :
    (𝔼 b, selectedCost R p pad m r s z b) ≤ 2^18 * limit := by
  refine ((p r s z).charge_le (read R r bytes) (pad r) (budget r s z)
    (m r s) (positive r s) (limit := fun _ => limit) (bounded r s)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, card_tag, nsmul_eq_mul]
  norm_num

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.mono
#audit_axioms ProtogaLattice.Akita.Automatic.union
#audit_axioms ProtogaLattice.Akita.Automatic.union_fin
#audit_axioms ProtogaLattice.Akita.Automatic.any_le
#audit_axioms ProtogaLattice.Akita.Automatic.cost_le
