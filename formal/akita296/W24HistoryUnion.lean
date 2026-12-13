import W24HistoryLoss

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1250000

namespace ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss

open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {n : ℕ}

private theorem indicator {a b c : Prop} {d : Fin n → Prop}
    [Decidable a] [Decidable b] [Decidable c] [DecidablePred d]
    (subset : a → b ∨ (∃ i, d i) ∨ c) :
    (if a then (1 : ℝ) else 0) ≤ (if b then 1 else 0) +
      (∑ i, if d i then 1 else 0) + (if c then 1 else 0) := by
  have step := indicator_union subset
  rw [add_assoc]
  refine step.trans (add_le_add le_rfl ((indicator_union (fun h : (∃ i, d i) ∨ c => h)).trans
    (add_le_add ?_ le_rfl)))
  have pos (i : Fin n) (_ : i ∈ Finset.univ) : (0 : ℝ) ≤ (if d i then 1 else 0) := by
    split <;> norm_num
  split
  next h =>
    obtain ⟨i, hi⟩ := h
    simpa only [ite_eq_left hi] using Finset.single_le_sum pos (Finset.mem_univ i)
  · exact Finset.sum_nonneg pos

variable {Id Seed A : Type} [SystemRows A] [Execution A] [Finite Id] [Fintype Seed] [Nonempty Seed]
  (registry : Id → A) (program : Fin n → Program Id Seed)
  (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees) (s : SetupVector)
  (miss dirty global : Randomness Id Seed → Prop)
  (subset : ∀ sample, miss sample → dirty sample ∨
    (∃ i, MissExecution registry (program i) s sample) ∨ global sample)

include subset

omit [Nonempty Seed] in
theorem shared_le :
    (𝔼 sample, if miss sample then (1 : ℝ) else 0) ≤
      (𝔼 sample, if dirty sample then (1 : ℝ) else 0) +
      (∑ i, AtSetup.miss registry (program i) s) +
      (𝔼 sample, if global sample then (1 : ℝ) else 0) := by
  unfold AtSetup.miss
  rw [← Finset.expect_sum_comm, ← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun sample _ => indicator (subset sample)

theorem summed (limited : ∀ i seed, (program i s seed).QueryBound (W24.HistoryCost.queries n)) :
    (𝔼 sample, if miss sample then (1 : ℝ) else 0) ≤
      (𝔼 sample, if dirty sample then (1 : ℝ) else 0) +
      (∑ i, (1 / 2 ^ 20 + (1 / 2 ^ 20 + (1 / 2 ^ 20 +
        ((∑ j : Index, AtSetup.matrixSuccess registry (program i) (budget n stream) fees s j) +
          AtSetup.game registry (program i) (budget n stream) s (HasHit registry)))))) +
      (𝔼 sample, if global sample then (1 : ℝ) else 0) := by
  refine (shared_le registry program s miss dirty global subset).trans
    (add_le_add (add_le_add le_rfl ?_) le_rfl)
  exact Finset.sum_le_sum fun i _ => joint_loss n stream registry (program i) fees s (limited i)

variable (length_le : n ≤ 64)
    (recording : (𝔼 sample, if dirty sample then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200)
    (memory : (𝔼 sample, if global sample then (1 : ℝ) else 0) ≤ 2 / 2 ^ 20 + 3 / 2 ^ 13)
    (limited : ∀ i seed, (program i s seed).QueryBound (W24.HistoryCost.queries n))
    (msis : ∀ i j, AtSetup.matrixSuccess registry (program i) (budget n stream) fees s j ≤ 1 / 2 ^ 23)
    (lane : ∀ i, AtSetup.game registry (program i) (budget n stream) s (HasHit registry) ≤ 1 / 2 ^ 19)

include recording memory limited msis lane

theorem combine_le :
    (𝔼 sample, if miss sample then (1 : ℝ) else 0) ≤ ceiling n := by
  have losses := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    bounded_loss n stream registry (program i) fees s (limited i) (msis i) (lane i)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at losses
  unfold ceiling
  rw [add_assoc _ (2 / 2 ^ 20 : ℝ) _]
  exact (shared_le registry program s miss dirty global subset).trans
    (add_le_add (add_le_add recording losses) memory)

include length_le in
theorem combine :
    (𝔼 sample, if miss sample then (1 : ℝ) else 0) < 1 / 2 ^ 10 :=
  lt_of_le_of_lt (combine_le registry program stream fees s miss dirty global subset
    recording memory limited msis lane) (ceiling_lt n length_le)

end
end ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.shared_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.summed
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.combine_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.combine
